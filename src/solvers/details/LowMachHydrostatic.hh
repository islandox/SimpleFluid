/** @file LowMachHydrostatic.hh
 * @brief Stored-pressure hydrostatic checks and the shared cell and face edge residual.
 */
#pragma once

#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include <cstddef>
#include <optional>

namespace SimpleFluid::Reacting::low_mach_detail
{
SIMPLEFLUID_SOLVERS_LOCAL std::optional<size_t> axial_column(const Solver::Mesh& mesh, const Solver::Vector& gravity);
SIMPLEFLUID_SOLVERS_LOCAL bool column_at_stored_pressure(const Solver::Mesh& mesh, size_t axis, double acceleration,
    double p0, const ScalarField& rho, const ScalarField& pi);
SIMPLEFLUID_SOLVERS_LOCAL bool stationary_phase_velocities(const Solver::CellState& cell);
SIMPLEFLUID_SOLVERS_LOCAL double balanced_pressure_residual(double pressure_difference, double mean_density,
    const Solver::Vector& acceleration, const Solver::Vector& direction);
} // namespace SimpleFluid::Reacting::low_mach_detail
