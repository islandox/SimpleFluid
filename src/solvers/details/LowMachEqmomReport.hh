/** @file LowMachEqmomReport.hh
 * @brief Rank-coherent physical and inversion diagnostics.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomStateReport report(const EqmomMesh& mesh, const EqmomSolverState& state);
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
