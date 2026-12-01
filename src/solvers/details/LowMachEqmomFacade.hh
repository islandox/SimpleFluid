/** @file LowMachEqmomFacade.hh
 * @brief Private adapters shared by the EQMOM public solver entry points.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"
#include "solvers/details/LowMachEqmomState.hh"

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL eqmom_transport_detail::EqmomFamilyCellState private_cell(
    const EqmomSolverCell& cell);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL eqmom_transport_detail::EqmomTransportFieldState private_state(
    const EqmomSolverState& state);
SIMPLEFLUID_SOLVERS_LOCAL void require_bindings(const EqmomMesh& mesh, const EqmomSolverState& state);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomAdvancementResult advance_fixed(
    const EqmomFaceField& carrier, const EqmomSolverState& state, double duration_s, const EqmomSolverOptions& options);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarEscapeResult advance_planar(const EqmomFaceField& carrier,
    const EqmomSolverState& state, EqmomPlanarMotion& motion, double target_surface, double duration_s,
    const EqmomSolverOptions& options, std::optional<std::string_view> top_boundary = {});
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomSolverState migrate(const EqmomMesh& mesh,
    const QbmmPopulationSchema& legacy, std::span<const EqmomLegacyCell> cells, const EqmomSolverBinding& target);
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
