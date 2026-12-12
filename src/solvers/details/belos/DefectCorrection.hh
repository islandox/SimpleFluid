/** @file DefectCorrection.hh
 * @brief Group rejected columns by correction tolerance and remaining iteration budget.
 */
#pragma once

#include "solvers/details/belos/ColumnAcceptance.hh"

#include <cstddef>
#include <vector>

namespace SimpleFluid
{

namespace
{

struct BatchCorrectionWork
{
    std::vector<int>& iterations;
    std::vector<int>& refinements;
    std::vector<bool>& retry_eligible;
    int maximum_iterations;

    int remaining_budget(std::size_t col) const;
};

struct DefectCorrectionGroup
{
    std::vector<int> columns;
    int iteration_budget;
    real_t tolerance;
};

template<class Magnitude, class GapAllowsRetry>
std::vector<int> pending_correction_columns(const BatchColumnResiduals<Magnitude>& residuals,
    const BatchColumnPolicy<Magnitude>& policy, const BatchCorrectionWork& work, GapAllowsRetry gap_allows_retry);

template<class Magnitude>
std::vector<DefectCorrectionGroup> group_defect_corrections(std::vector<int> pending,
    const BatchColumnResiduals<Magnitude>& residuals, const BatchColumnPolicy<Magnitude>& policy,
    const BatchCorrectionWork& work);

} // namespace

} // namespace SimpleFluid
