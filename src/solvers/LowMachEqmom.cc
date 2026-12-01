#include "solvers/LowMachEqmom.hh"

#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomReport.hh"
#include "solvers/details/LowMachEqmomRestart.hh"

namespace SimpleFluid::Reacting
{
EqmomAdvancementResult advance_eqmom_fixed(
    const EqmomFaceField& carrier, const EqmomSolverState& state, double duration_s, const EqmomSolverOptions& options)
{
    return eqmom_solver_detail::advance_fixed(carrier, state, duration_s, options);
}

EqmomAdvancementResult advance_eqmom_planar_ale(const EqmomFaceField& carrier, const EqmomSolverState& state,
    EqmomPlanarMotion& motion, double target_surface, double duration_s, const EqmomSolverOptions& options)
{
    return eqmom_solver_detail::advance_planar(carrier, state, motion, target_surface, duration_s, options).advance;
}

EqmomPlanarEscapeResult advance_eqmom_planar_ale_with_escape(const EqmomFaceField& carrier,
    const EqmomSolverState& state, EqmomPlanarMotion& motion, double target_surface, double duration_s,
    std::string_view top_boundary, const EqmomSolverOptions& options)
{
    return eqmom_solver_detail::advance_planar(
        carrier, state, motion, target_surface, duration_s, options, top_boundary);
}

std::vector<std::byte> serialize_eqmom_restart(const EqmomMesh& mesh, const EqmomSolverState& state,
    const EqmomRestartBinding& binding, const EqmomPlanarMotion* motion)
{
    return eqmom_restart_detail::serialize(mesh, state, binding, motion);
}

void restore_eqmom_restart(const EqmomMesh& mesh, std::span<const std::byte> payload, EqmomSolverState& receiver,
    const EqmomRestartBinding& binding, EqmomPlanarMotion* motion)
{
    eqmom_restart_detail::restore(mesh, payload, receiver, binding, motion);
}

EqmomSolverState migrate_qbmm_to_eqmom(const EqmomMesh& mesh, const QbmmPopulationSchema& legacy,
    std::span<const EqmomLegacyCell> cells, const EqmomSolverBinding& target)
{
    return eqmom_solver_detail::migrate(mesh, legacy, cells, target);
}

EqmomStateReport report_eqmom_state(const EqmomMesh& mesh, const EqmomSolverState& state)
{
    return eqmom_solver_detail::report(mesh, state);
}
} // namespace SimpleFluid::Reacting
