/** @file DefectCorrection.tcc
 * @brief Group rejected columns by correction tolerance and remaining iteration budget.
 */
#include "solvers/details/belos/DefectCorrection.hh"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace SimpleFluid
{

namespace
{

int BatchCorrectionWork::remaining_budget(std::size_t col) const
{
    return std::max(0, maximum_iterations - iterations[col]);
}

template<class Magnitude, class GapAllowsRetry>
std::vector<int> pending_correction_columns(const BatchColumnResiduals<Magnitude>& residuals,
    const BatchColumnPolicy<Magnitude>& policy, const BatchCorrectionWork& work, GapAllowsRetry gap_allows_retry)
{
    std::vector<int> pending;
    for (std::size_t col = 0; col < work.iterations.size(); ++col)
    {
        const bool recoverable = gap_allows_retry(col);
        if (work.retry_eligible[col] && residuals.needs_refinement(col, policy) && work.remaining_budget(col) > 0 &&
            recoverable)
        {
            pending.push_back(static_cast<int>(col));
        }
    }
    return pending;
}

template<class Magnitude>
std::vector<DefectCorrectionGroup> group_defect_corrections(std::vector<int> pending,
    const BatchColumnResiduals<Magnitude>& residuals, const BatchColumnPolicy<Magnitude>& policy,
    const BatchCorrectionWork& work)
{
    std::vector<real_t> tolerances(work.iterations.size(), real_t{});
    for (const int col : pending)
    {
        const auto ratio = residuals.relative(col, policy) / static_cast<Magnitude>(policy.tolerance(col));
        // Keep the scalar correction tolerance and remaining budget for each column.
        tolerances[col] = std::min(real_t{0.1}, real_t{0.5} / std::max(static_cast<real_t>(ratio), real_t{1}));
    }

    std::stable_sort(pending.begin(), pending.end(),
        [&](int left, int right)
        {
            const int left_budget = work.remaining_budget(left);
            const int right_budget = work.remaining_budget(right);
            if (left_budget != right_budget)
            {
                return left_budget < right_budget;
            }
            if (tolerances[left] != tolerances[right])
            {
                return tolerances[left] < tolerances[right];
            }
            return left < right;
        });

    std::vector<DefectCorrectionGroup> groups;
    for (const int col : pending)
    {
        const int budget = work.remaining_budget(col);
        const real_t tolerance = tolerances[col];
        if (!groups.empty() && groups.back().iteration_budget == budget && groups.back().tolerance == tolerance)
        {
            groups.back().columns.push_back(col);
        }
        else
        {
            groups.push_back({{col}, budget, tolerance});
        }
    }
    return groups;
}

} // namespace

} // namespace SimpleFluid
