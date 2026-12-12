/** @file ColumnAcceptance.tcc
 * @brief Resolve column tolerances and evaluate residuals for batched solver acceptance.
 */
#include "solvers/details/belos/ColumnAcceptance.hh"
#include "solvers/details/belos/BatchWork.hh"

#include <BelosTypes.hpp>
#include <Teuchos_Array.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<class Magnitude>
BatchColumnPolicy<Magnitude>::BatchColumnPolicy(const LinearSolverOptions& options, LinearResidualScaling scaling,
    const std::vector<ColumnResidualPolicy>& columns)
    : d_options(options), d_scaling(scaling), d_columns(columns)
{
}

template<class Magnitude>
real_t BatchColumnPolicy<Magnitude>::tolerance(std::size_t col) const
{
    return !d_columns.empty() && d_columns[col].tolerance.has_value() ? *d_columns[col].tolerance
                                                                      : d_options.tolerance;
}

template<class Magnitude>
Magnitude BatchColumnPolicy<Magnitude>::absolute_tolerance(std::size_t col) const
{
    return static_cast<Magnitude>(!d_columns.empty() && d_columns[col].absolute_tolerance.has_value()
                                      ? *d_columns[col].absolute_tolerance
                                      : d_options.absolute_tolerance);
}

template<class Magnitude>
Magnitude BatchColumnPolicy<Magnitude>::rhs_norm_floor(std::size_t col) const
{
    return static_cast<Magnitude>(!d_columns.empty() && d_columns[col].rhs_norm_floor.has_value()
                                      ? *d_columns[col].rhs_norm_floor
                                      : d_scaling.rhs_norm_floor);
}

template<class Magnitude>
Magnitude BatchColumnPolicy<Magnitude>::scale(std::size_t col, Magnitude rhs_norm) const
{
    return std::max(rhs_norm, rhs_norm_floor(col));
}

template<class Magnitude>
Magnitude BatchColumnPolicy<Magnitude>::bound(std::size_t col, Magnitude scale) const
{
    return std::max(absolute_tolerance(col), static_cast<Magnitude>(tolerance(col)) * scale);
}

template<class Magnitude>
Magnitude BatchColumnPolicy<Magnitude>::relative(Magnitude residual_norm, Magnitude scale)
{
    return scale > Magnitude{} ? residual_norm / scale : residual_norm;
}

template<class Magnitude>
real_t BatchColumnPolicy<Magnitude>::manager_tolerance(std::size_t width) const
{
    real_t result = d_options.tolerance;
    for (std::size_t col = 0; col < width; ++col)
    {
        result = std::min(result, tolerance(col));
    }
    return result;
}

template<TpetraTypePack Pack, class GetWorkspace, class PrepareWarmGuess>
std::optional<LinearSolveStatistics> prepare_batch_initial_residual(const typename Pack::multi_vector_type& rhs,
    typename Pack::multi_vector_type& solution,
    const BatchColumnPolicy<typename BelosLinearSolver<Pack>::magnitude_type>& policy, bool zero_initial_guess,
    LinearSolveTimings& timings, GetWorkspace get_workspace, PrepareWarmGuess prepare_warm_guess)
{
    using scalar_type = typename Pack::scalar_type;
    using magnitude_type = typename BelosLinearSolver<Pack>::magnitude_type;
    if (!zero_initial_guess)
    {
        const auto prep_start = std::chrono::steady_clock::now();
        prepare_warm_guess();
        timings.residual_check_seconds += elapsed_seconds(prep_start);
        return std::nullopt;
    }

    solution.putScalar(scalar_type{});
    get_workspace().update(scalar_type{1}, rhs, scalar_type{});
    const std::size_t width = rhs.getNumVectors();
    for (std::size_t col = 0; col < width; ++col)
    {
        if (policy.absolute_tolerance(col) <= magnitude_type{})
        {
            return std::nullopt;
        }
    }

    const auto check_start = std::chrono::steady_clock::now();
    Teuchos::Array<magnitude_type> rhs_norms(width);
    rhs.norm2(rhs_norms());
    magnitude_type max_rhs_norm{};
    for (std::size_t col = 0; col < width; ++col)
    {
        if (!std::isfinite(rhs_norms[col]) || rhs_norms[col] > policy.absolute_tolerance(col))
        {
            timings.residual_check_seconds += elapsed_seconds(check_start);
            return std::nullopt;
        }
        max_rhs_norm = std::max(max_rhs_norm, rhs_norms[col]);
    }
    timings.residual_check_seconds += elapsed_seconds(check_start);

    LinearSolveStatistics result;
    result.converged = true;
    result.rhs_norm = static_cast<real_t>(max_rhs_norm);
    result.timings = timings;
    result.column_statistics.reserve(width);
    for (std::size_t col = 0; col < width; ++col)
    {
        const auto norm = static_cast<real_t>(rhs_norms[col]);
        result.column_statistics.push_back(ColumnLinearSolveStatistics{true, true, real_t{}, norm, norm, 0});
    }
    return result;
}

template<class Magnitude>
BatchColumnResiduals<Magnitude>::BatchColumnResiduals(std::size_t width)
    : rhs_norms(width), residual_norms(width)
{
}

template<class Magnitude>
template<class MultiVector, class GetWorkspace>
void BatchColumnResiduals<Magnitude>::measure(const MultiVector& rhs, GetWorkspace get_workspace)
{
    rhs.norm2(rhs_norms());
    get_workspace().norm2(residual_norms());
}

template<class Magnitude>
BatchResidualSummary BatchColumnResiduals<Magnitude>::summarize(
    const BatchColumnPolicy<Magnitude>& policy, BatchResidualGap gap) const
{
    Magnitude max_rhs{};
    Magnitude max_relative{};
    Magnitude worst_ratio{};
    bool all_accepted = true;
    bool all_within_gap = true;
    bool any_within_gap = false;
    bool any_nonfinite = false;
    for (std::size_t col = 0; col < rhs_norms.size(); ++col)
    {
        if (!finite(col))
        {
            any_nonfinite = true;
            all_accepted = false;
            all_within_gap = false;
            continue;
        }
        max_rhs = std::max(max_rhs, rhs_norms[col]);
        const auto scale = policy.scale(col, rhs_norms[col]);
        const auto rel = policy.relative(residual_norms[col], scale);
        if (!std::isfinite(rel))
        {
            any_nonfinite = true;
            all_accepted = false;
            all_within_gap = false;
            continue;
        }
        max_relative = std::max(max_relative, rel);
        const auto bound = policy.bound(col, scale);
        const bool rejected =
            gap == BatchResidualGap::Native ? residual_norms[col] > bound : !(residual_norms[col] <= bound);
        if (rejected)
        {
            all_accepted = false;
            const auto tolerance = static_cast<Magnitude>(policy.tolerance(col));
            worst_ratio = std::max(worst_ratio, rel / tolerance);
            const auto limit =
                gap == BatchResidualGap::Gmres
                    ? std::max(Magnitude{8} * tolerance,
                          static_cast<Magnitude>(std::sqrt(std::numeric_limits<Magnitude>::epsilon())))
                    : Magnitude{2} * tolerance;
            if (rel > limit)
            {
                all_within_gap = false;
            }
            else
            {
                any_within_gap = true;
            }
        }
    }
    const auto infinity = std::numeric_limits<real_t>::infinity();
    return {any_nonfinite ? infinity : static_cast<real_t>(max_rhs),
        any_nonfinite ? infinity : static_cast<real_t>(max_relative),
        any_nonfinite ? infinity : static_cast<real_t>(worst_ratio), !any_nonfinite && all_accepted,
        !any_nonfinite && all_within_gap, any_within_gap};
}

template<class Magnitude>
bool BatchColumnResiduals<Magnitude>::finite(std::size_t col) const
{
    return std::isfinite(rhs_norms[col]) && std::isfinite(residual_norms[col]);
}

template<class Magnitude>
bool BatchColumnResiduals<Magnitude>::needs_refinement(
    std::size_t col, const BatchColumnPolicy<Magnitude>& policy) const
{
    const auto bound = policy.bound(col, policy.scale(col, rhs_norms[col]));
    return !finite(col) || residual_norms[col] > bound;
}

template<class Magnitude>
Magnitude BatchColumnResiduals<Magnitude>::relative(std::size_t col, const BatchColumnPolicy<Magnitude>& policy) const
{
    return policy.relative(residual_norms[col], policy.scale(col, rhs_norms[col]));
}

template<TpetraTypePack Pack>
BatchResidualCheck<Pack>::BatchResidualCheck(
    const multi_vector_type& rhs, const BatchColumnPolicy<magnitude_type>& policy,
    BatchResidualGap gap, int verbosity, real_t manager_tolerance)
    : columns(rhs.getNumVectors()), d_rhs(rhs), d_policy(policy), d_gap(gap), d_verbosity(verbosity),
      d_manager_tolerance(manager_tolerance)
{
}

template<TpetraTypePack Pack>
template<class GetWorkspace, class StandardResidual, class AccurateResidual>
void BatchResidualCheck<Pack>::check(
    GetWorkspace get_workspace, StandardResidual standard_residual, AccurateResidual accurate_residual,
    LinearSolveTimings& timings, bool& reported_accurate_residual)
{
    const auto check_start = std::chrono::steady_clock::now();
    if (d_use_accurate_residual && accurate_residual())
    {
        columns.measure(d_rhs, get_workspace);
        summary = columns.summarize(d_policy, d_gap);
        timings.residual_check_seconds += elapsed_seconds(check_start);
        return;
    }

    standard_residual(&summary.max_rhs);
    columns.measure(d_rhs, get_workspace);
    summary = columns.summarize(d_policy, d_gap);
    const bool within_gap = d_gap == BatchResidualGap::Native
                                ? summary.any_unaccepted_within_gap
                                : d_gap == BatchResidualGap::Gmres && summary.all_unaccepted_within_gap;
    if (!summary.all_accepted && within_gap && summary.worst_unaccepted_ratio > real_t{1} && accurate_residual())
    {
        d_use_accurate_residual = true;
        const auto standard = summary.max_relative;
        columns.measure(d_rhs, get_workspace);
        summary = columns.summarize(d_policy, d_gap);
        if (!reported_accurate_residual)
        {
            if (d_rhs.getMap()->getComm()->getRank() == 0 && (d_verbosity & Belos::Warnings))
            {
                std::ostringstream message;
                message.precision(std::numeric_limits<real_t>::max_digits10);
                message << "BelosLinearSolver CRS residual precision check: standard=" << standard
                        << " compensated=" << summary.max_relative << " tolerance=" << d_manager_tolerance << '\n';
                std::cerr << message.str();
            }
            reported_accurate_residual = true;
        }
    }
    timings.residual_check_seconds += elapsed_seconds(check_start);
}

template<class Magnitude>
LinearSolveStatistics build_batch_column_statistics(const BatchColumnResiduals<Magnitude>& columns,
    const BatchColumnPolicy<Magnitude>& policy, const std::vector<int>& column_refinements,
    const std::vector<int>& column_iterations)
{
    const auto infinity = std::numeric_limits<real_t>::infinity();
    LinearSolveStatistics result;
    result.converged = true;
    result.column_statistics.resize(columns.rhs_norms.size());
    for (std::size_t col = 0; col < columns.rhs_norms.size(); ++col)
    {
        const auto b_norm = columns.rhs_norms[col];
        const auto r_norm = columns.residual_norms[col];
        const bool finite = columns.finite(col);
        const auto scale = policy.scale(col, b_norm);
        const auto achieved = finite ? static_cast<real_t>(policy.relative(r_norm, scale)) : infinity;
        const auto bound = policy.bound(col, scale);
        const bool converged = finite && std::isfinite(achieved) && r_norm <= bound;
        result.converged = result.converged && converged;
        if (!std::isfinite(achieved))
        {
            result.achieved_tolerance = infinity;
        }
        else if (std::isfinite(result.achieved_tolerance))
        {
            result.achieved_tolerance = std::max(result.achieved_tolerance, achieved);
        }
        result.rhs_norm = finite ? std::max(result.rhs_norm, static_cast<real_t>(b_norm)) : infinity;
        result.column_statistics[col] = ColumnLinearSolveStatistics{converged, false, achieved,
            static_cast<real_t>(r_norm), static_cast<real_t>(b_norm), column_refinements[col], column_iterations[col]};
    }
    return result;
}

template<TpetraTypePack Pack>
void record_batch_work(LinearSolveStatistics& result, int iterations, std::size_t preconditioner_builds,
    const CountingLinearOperator<Pack>& counting_op, const LinearSolveTimings& timings)
{
    const bool batched = result.column_statistics.size() > 1;
    result.iterations = iterations;
    result.execution_mode = batched ? MultiRhsExecutionMode::BatchedKrylov : MultiRhsExecutionMode::SingleRhs;
    result.batch_krylov_iterations = batched ? iterations : 0;
    result.preconditioner_builds = preconditioner_builds;
    result.operator_apply_calls = counting_op.calls();
    result.operator_column_applies = counting_op.column_applies();
    result.max_batch_width = counting_op.max_batch_width();
    result.timings = timings;
}

} // namespace

} // namespace SimpleFluid
