/** @file BelosBatchSolve.tcc
 * @brief Drive batched GMRES, record iterations and retry eligible columns.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/details/LinearSolveTiming.hh"
#include "solvers/details/belos/BatchWork.hh"
#include "solvers/details/belos/ColumnAcceptance.hh"
#include "solvers/details/belos/DefectCorrection.hh"

#include <BelosIteration.hpp>
#include <BelosPseudoBlockGmresSolMgr.hpp>
#include <BelosStatusTest.hpp>
#include <Teuchos_Array.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

namespace
{

/**
 * @brief Observe the first block-Krylov iteration meeting each column's bound.
 *
 * Belos exposes only a manager-wide iteration count. A column that converges
 * early therefore cannot be charged the iterations another column needed.
 * PseudoBlockGMRES has a debug status-test hook that is called once per block
 * iteration; the native residual norms, current linear-system indices, and the
 * pass's local-to-original column map give the scalar-equivalent convergence
 * iteration for every still-active column. The mapped target and bounds are
 * reset for each solve pass, including packed defect-correction passes.
 */
template<TpetraTypePack Pack>
class ColumnIterationRecorder final
    : public Belos::StatusTest<typename Pack::scalar_type,
          typename Pack::multi_vector_type, typename Pack::operator_type>
{
public:
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using magnitude_type = typename Teuchos::ScalarTraits<scalar_type>::magnitudeType;
    using iteration_type = Belos::Iteration<scalar_type, multi_vector_type, operator_type>;

    ColumnIterationRecorder(
        std::vector<int>& first_iterations,
        const std::vector<magnitude_type>& convergence_bounds,
        const std::vector<int>& local_to_original_columns)
        : d_first_iterations(first_iterations), d_convergence_bounds(convergence_bounds),
          d_local_to_original_columns(local_to_original_columns)
    {
    }

    Belos::StatusType checkStatus(iteration_type* iteration) override
    {
        if (iteration != nullptr)
        {
            std::vector<magnitude_type> residual_norms;
            (void)iteration->getNativeResiduals(&residual_norms);
            const auto& active = iteration->getProblem().getLSIndex();
            const int iteration_count = iteration->getNumIters();
            const std::size_t count = std::min(residual_norms.size(), active.size());
            for (std::size_t index = 0; index < count; ++index)
            {
                const int local_column = active[index];
                if (local_column < 0
                    || static_cast<std::size_t>(local_column) >= d_local_to_original_columns.size())
                {
                    continue;
                }
                const int column = d_local_to_original_columns[local_column];
                if (column < 0
                    || static_cast<std::size_t>(column) >= d_first_iterations.size()
                    || static_cast<std::size_t>(column) >= d_convergence_bounds.size()
                    || d_first_iterations[column] >= 0)
                {
                    continue;
                }
                const auto norm = residual_norms[index];
                if (std::isfinite(norm) && norm <= d_convergence_bounds[column])
                {
                    d_first_iterations[column] = iteration_count;
                }
            }
        }
        d_status = Belos::Undefined;
        return d_status;
    }

    Belos::StatusType getStatus() const override { return d_status; }

    void reset() override { d_status = Belos::Undefined; }

    void print(std::ostream& os, int = 0) const override
    {
        os << "ColumnIterationRecorder";
    }

private:
    std::vector<int>& d_first_iterations;
    const std::vector<magnitude_type>& d_convergence_bounds;
    const std::vector<int>& d_local_to_original_columns;
    Belos::StatusType d_status = Belos::Undefined;
};

template<TpetraTypePack Pack> struct BelosBatchIterationRecorder
{
    using Solver = BelosLinearSolver<Pack>;
    using magnitude_type = typename Solver::magnitude_type;
    using multi_vector_type = typename Pack::multi_vector_type;

    std::size_t batch_width;
    LinearSolverBackend backend;
    std::vector<int>& first_iterations;
    std::vector<magnitude_type>& convergence_bounds;
    std::vector<int>& local_to_original;

    void begin_pass(const std::vector<int>& original_columns, const multi_vector_type& rhs,
        const BatchColumnPolicy<magnitude_type>* input_policy, real_t correction_tolerance) const
    {
        first_iterations.assign(batch_width, -1);
        convergence_bounds.resize(batch_width);
        local_to_original = original_columns;
        if (original_columns.empty())
        {
            return;
        }

        Teuchos::Array<magnitude_type> rhs_norms(original_columns.size());
        rhs.norm2(rhs_norms());
        for (std::size_t local = 0; local < original_columns.size(); ++local)
        {
            const std::size_t col = static_cast<std::size_t>(original_columns[local]);
            // For a correction pass use the inner solve's RHS and tolerance.
            // The original column policy still governs final acceptance.
            convergence_bounds[col] = input_policy
                                          ? input_policy->bound(col, input_policy->scale(col, rhs_norms[local]))
                                          : static_cast<magnitude_type>(correction_tolerance) * rhs_norms[local];
        }
    }

    void install(const Teuchos::RCP<typename Solver::solver_type>& manager) const
    {
        if (backend != LinearSolverBackend::Gmres)
        {
            return;
        }
        const auto gmres = Teuchos::rcp_dynamic_cast<
            Belos::PseudoBlockGmresSolMgr<typename Pack::scalar_type, multi_vector_type, typename Pack::operator_type>>(
            manager, false);
        if (!gmres.is_null())
        {
            // A retained Belos status test continues to reference the same member records.
            gmres->setDebugStatusTest(Teuchos::rcp(
                new ColumnIterationRecorder<Pack>(first_iterations, convergence_bounds, local_to_original)));
        }
    }

    void accumulate(
        const std::vector<int>& original_columns, int pass_iterations, std::vector<int>& column_iterations) const
    {
        for (const int col : original_columns)
        {
            const int observed = first_iterations[col];
            column_iterations[col] += observed >= 0 ? observed : pass_iterations;
        }
    }
};

template<TpetraTypePack Pack> struct BelosBatchProblem
{
    using Solver = BelosLinearSolver<Pack>;
    using multi_vector_type = typename Pack::multi_vector_type;

    const Teuchos::RCP<typename Solver::problem_type>& problem;
    const Teuchos::RCP<typename Solver::solver_type>& manager;
    const Teuchos::RCP<Teuchos::ParameterList>& parameters;
    const Teuchos::RCP<multi_vector_type>& residual;
    const Teuchos::RCP<multi_vector_type>& original_x;
    const Teuchos::RCP<const multi_vector_type>& original_b;
    const LinearSolverOptions& options;

    std::pair<Belos::ReturnType, int> solve(LinearSolveTimings& timings) const
    {
        const auto start = std::chrono::steady_clock::now();
        const auto status = manager->solve();
        const double seconds = elapsed_seconds(start);
        timings.solve_seconds += seconds;
        const int iterations = manager->getNumIters();
        linear_timing_detail::Scope::record_krylov_pass(seconds, iterations, options);
        return {status, iterations};
    }

    void restore_original_vectors() const
    {
        problem->setLHS(original_x);
        problem->setRHS(original_b);
        problem->setInitResVec(residual);
        problem->setInitPrecResVec(Teuchos::null);
        (void) problem->setProblem();
    }
};

struct BelosCorrectionResult
{
    bool problem_ready;
    bool converged;
    int iterations;
};

template<TpetraTypePack Pack, class GetWorkspace, class Configure>
BelosCorrectionResult solve_gmres_correction_group(const DefectCorrectionGroup& group,
    const BelosBatchProblem<Pack>& batch, const BelosBatchIterationRecorder<Pack>& recorder, GetWorkspace get_workspace,
    Configure configure, BatchCorrectionWork& work, LinearSolveTimings& timings)
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    const std::size_t width = group.columns.size();
    auto defect = Teuchos::rcp(new multi_vector_type(batch.original_b->getMap(), width));
    auto correction = Teuchos::rcp(new multi_vector_type(batch.original_x->getMap(), width));
    correction->putScalar(scalar_type{});
    for (std::size_t local = 0; local < width; ++local)
    {
        const auto source = get_workspace().getData(group.columns[local]);
        auto destination = defect->getDataNonConst(local);
        std::copy(source.begin(), source.end(), destination.begin());
    }

    recorder.begin_pass(group.columns, *defect, nullptr, group.tolerance);
    configure(group.tolerance, group.iteration_budget, width);
    recorder.install(batch.manager);
    batch.manager->setParameters(batch.parameters);

    BelosCorrectionResult result{true, false, 0};
    try
    {
        batch.problem->setLHS(correction);
        batch.problem->setRHS(defect);
        batch.problem->setInitResVec(defect);
        batch.problem->setInitPrecResVec(Teuchos::null);
        if (!batch.problem->setProblem())
        {
            batch.restore_original_vectors();
            return {false, false, 0};
        }

        const auto [status, iterations] = batch.solve(timings);
        // A later group's solve replaces the manager's loss-of-accuracy flag.
        const bool retry_eligible = status == Belos::Converged || batch.manager->isLOADetected();
        result.iterations = iterations;
        recorder.accumulate(group.columns, result.iterations, work.iterations);
        for (const int col : group.columns)
        {
            ++work.refinements[col];
            work.retry_eligible[col] = retry_eligible;
        }
        for (std::size_t local = 0; local < width; ++local)
        {
            const auto source = correction->getData(local);
            auto destination = batch.original_x->getDataNonConst(group.columns[local]);
            for (std::size_t row = 0; row < source.size(); ++row)
            {
                destination[row] += source[row];
            }
        }
        result.converged = status == Belos::Converged;
    }
    catch (...)
    {
        batch.restore_original_vectors();
        throw;
    }
    batch.restore_original_vectors();
    return result;
}

template<TpetraTypePack Pack, class GetWorkspace, class Configure>
BelosCorrectionResult solve_gmres_correction_round(const std::vector<DefectCorrectionGroup>& groups,
    const BelosBatchProblem<Pack>& batch, const BelosBatchIterationRecorder<Pack>& recorder, GetWorkspace get_workspace,
    Configure configure, BatchCorrectionWork& work, LinearSolveTimings& timings)
{
    BelosCorrectionResult result{true, true, 0};
    for (const auto& group : groups)
    {
        const auto group_result =
            solve_gmres_correction_group(group, batch, recorder, get_workspace, configure, work, timings);
        if (!group_result.problem_ready)
        {
            return {false, false, 0};
        }
        result.iterations += group_result.iterations;
        result.converged = result.converged && group_result.converged;
    }
    return result;
}

template<TpetraTypePack Pack, class Configure, class SetProblem>
BelosCorrectionResult refine_belos_scalar(real_t tolerance, const BelosBatchProblem<Pack>& batch,
    const BelosBatchIterationRecorder<Pack>& recorder, Configure configure, SetProblem set_problem,
    BatchCorrectionWork& work, LinearSolveTimings& timings)
{
    // The dispatcher uses column-serial execution here. Reuse the original LHS
    // to preserve the scalar warm-start correction and residual-gap semantics.
    if (recorder.batch_width != 1)
    {
        throw std::logic_error("Non-GMRES refinement requires column-serial execution.");
    }
    const std::vector<int> column_scope{0};
    recorder.begin_pass(column_scope, *batch.original_b, nullptr, tolerance);
    configure(tolerance, work.remaining_budget(0), recorder.batch_width);
    batch.manager->setParameters(batch.parameters);
    if (!set_problem())
    {
        return {false, false, 0};
    }

    const auto [status, iterations] = batch.solve(timings);
    recorder.accumulate(column_scope, iterations, work.iterations);
    ++work.refinements[0];
    work.retry_eligible[0] = status == Belos::Converged;
    return {true, status == Belos::Converged, iterations};
}

} // namespace

template<TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_contiguous_batch(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, multi_vector_type& solution, const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling, const std::vector<ColumnResidualPolicy>& column_policies,
    bool zero_initial_guess, const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const std::size_t width = rhs.getNumVectors();
    const bool gmres = options.backend == LinearSolverBackend::Gmres;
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

    auto x = Teuchos::rcpFromRef(solution);
    auto b = Teuchos::rcpFromRef(rhs);
    std::vector<int> column_iterations(width, 0);
    const BelosBatchIterationRecorder<Pack> recorder{width, options.backend, d_column_convergence_iterations,
        d_column_convergence_bounds, d_column_convergence_columns};
    std::vector<int> initial_columns(width);
    for (std::size_t col = 0; col < width; ++col)
    {
        initial_columns[col] = static_cast<int>(col);
    }
    recorder.begin_pass(initial_columns, rhs, &policy, real_t{});

    auto belos_options = options;
    belos_options.tolerance = manager_tolerance;
    const std::size_t setup_before = d_preconditioner_setup_count;
    const bool rebuild_solver = !has_compatible_maps(matrix) || !d_backend.has_value() || *d_backend != options.backend;
    if (rebuild_solver)
    {
        invalidate_preconditioner();
        d_solver = Teuchos::null;
        d_backend.reset();
        d_raw_operator = matrix;
        d_problem = Teuchos::rcp(new problem_type(counting_op_base, x, b));
    }
    else
    {
        d_raw_operator = matrix;
        d_problem->setOperator(counting_op_base);
        d_problem->setLHS(x);
        d_problem->setRHS(b);
    }
    configure(belos_options, width);
    if (!rebuild_solver)
    {
        d_solver->setParameters(d_parameters);
    }
    const auto prec_start = std::chrono::steady_clock::now();
    configure_preconditioner(matrix, options, preconditioning_matrix);
    timings.preconditioner_setup_seconds += elapsed_seconds(prec_start);
    if (!set_problem_with_prepared_residual())
    {
        return {};
    }
    if (rebuild_solver)
    {
        d_solver = create_solver(options.backend);
        d_backend = options.backend;
    }

    const BelosBatchProblem<Pack> batch{d_problem, d_solver, d_parameters, d_residual_workspace, x, b, options};
    recorder.install(d_solver);
    auto [return_status, iterations] = batch.solve(timings);
    recorder.accumulate(initial_columns, iterations, column_iterations);
    const bool initial_retry_eligible = return_status == Belos::Converged || (gmres && d_solver->isLOADetected());
    std::vector<bool> retry_eligible(width, initial_retry_eligible);

    BatchResidualCheck<Pack> residual(
        rhs, policy, gmres ? BatchResidualGap::Gmres : BatchResidualGap::Scalar, options.verbosity, manager_tolerance);
    const auto standard_residual = [&](real_t* max_rhs)
    { (void) true_relative_residual(counting_op_base, rhs, solution, residual_scaling, max_rhs); };
    const auto accurate_residual = [&] { return accurate_crs_residual(matrix, rhs, solution); };
    const auto checked_residual = [&]
    { residual.check(get_workspace, standard_residual, accurate_residual, timings, d_reported_accurate_residual); };
    checked_residual();

    auto refinement_options = belos_options;
    const int maximum_refinements = gmres ? 4 : 2;
    std::array<real_t, 5> refinement_residuals{residual.summary.max_relative};
    std::size_t refinement_count = 1;
    std::vector<int> column_refinements(width, 0);
    BatchCorrectionWork work{column_iterations, column_refinements, retry_eligible, options.max_iterations};
    const auto configure_correction = [&](real_t tolerance, int budget, std::size_t group_width)
    {
        refinement_options.tolerance = tolerance;
        refinement_options.max_iterations = budget;
        configure(refinement_options, group_width);
    };
    const auto set_scalar_problem = [&] { return set_problem_with_prepared_residual(); };

    bool residual_workspace_current = true;
    for (int refinement = 0;
        refinement < maximum_refinements && !residual.summary.all_accepted &&
        std::isfinite(residual.summary.worst_unaccepted_ratio) && residual.summary.worst_unaccepted_ratio > real_t{1} &&
        residual.summary.all_unaccepted_within_gap;
        ++refinement)
    {
        auto pending = pending_correction_columns(residual.columns, policy, work, [](std::size_t) { return true; });
        if (pending.empty())
        {
            break;
        }

        BelosCorrectionResult correction{};
        if (gmres)
        {
            const auto groups = group_defect_corrections(std::move(pending), residual.columns, policy, work);
            correction = solve_gmres_correction_round(
                groups, batch, recorder, get_workspace, configure_correction, work, timings);
        }
        else
        {
            refinement_options.tolerance *= real_t{0.1};
            if (!(refinement_options.tolerance > real_t{}))
            {
                break;
            }
            correction = refine_belos_scalar(
                refinement_options.tolerance, batch, recorder, configure_correction, set_scalar_problem, work, timings);
        }
        if (!correction.problem_ready)
        {
            residual_workspace_current = false;
            break;
        }
        iterations += correction.iterations;
        return_status = correction.converged ? Belos::Converged : Belos::Unconverged;
        checked_residual();
        refinement_residuals[refinement_count++] = residual.summary.max_relative;
    }

    if (!residual_workspace_current)
    {
        const auto check_start = std::chrono::steady_clock::now();
        standard_residual(&residual.summary.max_rhs);
        residual.columns.measure(rhs, get_workspace);
        timings.residual_check_seconds += elapsed_seconds(check_start);
    }

    auto result = build_batch_column_statistics(residual.columns, policy, column_refinements, column_iterations);
    if (column_policies.empty())
    {
        if (std::isfinite(result.achieved_tolerance))
        {
            result.achieved_tolerance = residual.summary.max_relative;
        }
        if (!std::isfinite(result.rhs_norm))
        {
            result.rhs_norm = residual.summary.max_rhs;
        }
    }

    // Belos::Errors is zero and denotes diagnostics that are always printed.
    if (!result.converged)
    {
        if (gmres && refinement_count > 1 && rhs.getMap()->getComm()->getRank() == 0 &&
            (options.verbosity & Belos::Warnings))
        {
            std::ostringstream message;
            message.precision(std::numeric_limits<real_t>::max_digits10);
            message << "GMRES defect residuals at original RHS scaling:";
            for (std::size_t i = 0; i < refinement_count; ++i)
            {
                message << ' ' << refinement_residuals[i];
            }
            std::cerr << message.str() << '\n';
        }
        report_failed_solve(rhs, belos_options, residual_scaling, return_status, iterations);
    }
    record_batch_work(result, iterations, d_preconditioner_setup_count - setup_before, *counting_op, timings);
    return result;
}

} // namespace SimpleFluid
