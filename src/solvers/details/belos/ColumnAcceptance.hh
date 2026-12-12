/** @file ColumnAcceptance.hh
 * @brief Resolve column tolerances and evaluate residuals for batched solver acceptance.
 */
#pragma once

#include "solvers/BelosLinearSolver.hh"

#include <Teuchos_Array.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<class Magnitude> class BatchColumnPolicy
{
public:
    BatchColumnPolicy(const LinearSolverOptions& options, LinearResidualScaling scaling,
        const std::vector<ColumnResidualPolicy>& columns);

    real_t tolerance(std::size_t col) const;
    Magnitude absolute_tolerance(std::size_t col) const;
    Magnitude rhs_norm_floor(std::size_t col) const;
    Magnitude scale(std::size_t col, Magnitude rhs_norm) const;
    Magnitude bound(std::size_t col, Magnitude scale) const;
    static Magnitude relative(Magnitude residual_norm, Magnitude scale);
    real_t manager_tolerance(std::size_t width) const;

private:
    const LinearSolverOptions& d_options;
    LinearResidualScaling d_scaling;
    const std::vector<ColumnResidualPolicy>& d_columns;
};

template<TpetraTypePack Pack, class GetWorkspace, class PrepareWarmGuess>
std::optional<LinearSolveStatistics> prepare_batch_initial_residual(const typename Pack::multi_vector_type& rhs,
    typename Pack::multi_vector_type& solution,
    const BatchColumnPolicy<typename BelosLinearSolver<Pack>::magnitude_type>& policy, bool zero_initial_guess,
    LinearSolveTimings& timings, GetWorkspace get_workspace, PrepareWarmGuess prepare_warm_guess);

enum class BatchResidualGap
{
    Gmres,
    Scalar,
    Native,
};

struct BatchResidualSummary
{
    real_t max_rhs = {};
    real_t max_relative = {};
    real_t worst_unaccepted_ratio = {};
    bool all_accepted = false;
    bool all_unaccepted_within_gap = false;
    bool any_unaccepted_within_gap = false;
};

template<class Magnitude> class BatchColumnResiduals
{
public:
    explicit BatchColumnResiduals(std::size_t width);

    template<class MultiVector, class GetWorkspace>
    void measure(const MultiVector& rhs, GetWorkspace get_workspace);
    BatchResidualSummary summarize(const BatchColumnPolicy<Magnitude>& policy, BatchResidualGap gap) const;
    bool finite(std::size_t col) const;
    bool needs_refinement(std::size_t col, const BatchColumnPolicy<Magnitude>& policy) const;
    Magnitude relative(std::size_t col, const BatchColumnPolicy<Magnitude>& policy) const;

    Teuchos::Array<Magnitude> rhs_norms;
    Teuchos::Array<Magnitude> residual_norms;
};

template<TpetraTypePack Pack> class BatchResidualCheck
{
public:
    using magnitude_type = typename BelosLinearSolver<Pack>::magnitude_type;
    using multi_vector_type = typename Pack::multi_vector_type;

    BatchResidualCheck(const multi_vector_type& rhs, const BatchColumnPolicy<magnitude_type>& policy,
        BatchResidualGap gap, int verbosity, real_t manager_tolerance);

    template<class GetWorkspace, class StandardResidual, class AccurateResidual>
    void check(GetWorkspace get_workspace, StandardResidual standard_residual, AccurateResidual accurate_residual,
        LinearSolveTimings& timings, bool& reported_accurate_residual);

    BatchColumnResiduals<magnitude_type> columns;
    BatchResidualSummary summary;

private:
    const multi_vector_type& d_rhs;
    const BatchColumnPolicy<magnitude_type>& d_policy;
    BatchResidualGap d_gap;
    int d_verbosity;
    real_t d_manager_tolerance;
    bool d_use_accurate_residual = false;
};

template<class Magnitude>
LinearSolveStatistics build_batch_column_statistics(const BatchColumnResiduals<Magnitude>& columns,
    const BatchColumnPolicy<Magnitude>& policy, const std::vector<int>& column_refinements,
    const std::vector<int>& column_iterations);

} // namespace

} // namespace SimpleFluid
