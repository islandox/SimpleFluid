/** @file LowMachEqmomRestart.hh
 * @brief Private v12 EQMOM archive implementation.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"

namespace SimpleFluid::Reacting::eqmom_restart_detail
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::vector<std::byte> serialize(const EqmomMesh& mesh,
    const EqmomSolverState& state, const EqmomRestartBinding& binding, const EqmomPlanarMotion* motion);
SIMPLEFLUID_SOLVERS_LOCAL void restore(const EqmomMesh& mesh, std::span<const std::byte> payload,
    EqmomSolverState& receiver, const EqmomRestartBinding& binding, EqmomPlanarMotion* motion);
} // namespace SimpleFluid::Reacting::eqmom_restart_detail
