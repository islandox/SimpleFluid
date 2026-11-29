/** @file LowMachQbmmReport.hh
 * @brief Private balance projection shared by QBMM reports and restart.
 */
#pragma once

#include "solvers/LowMachMixtureSolver.hh"
#include "utils/export_helper.hh"
#include <map>
#include <optional>
#include <string>

namespace SimpleFluid::Reacting::qbmm_report_detail
{
SIMPLEFLUID_SOLVERS_LOCAL std::map<std::string, double> qbmm_declared_elements(const SpeciesCatalog& catalog);
SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::QbmmBalances qbmm_balance_diagnostics(
    const LowMachMixtureSolver::Diagnostics& stats);
SIMPLEFLUID_SOLVERS_LOCAL std::optional<LowMachMixtureSolver::QbmmBalances> qbmm_archived_native_balances(
    const LowMachMixtureSolver::Diagnostics& stats);
} // namespace SimpleFluid::Reacting::qbmm_report_detail
