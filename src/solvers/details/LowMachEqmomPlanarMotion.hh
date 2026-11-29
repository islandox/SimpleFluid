/** @file LowMachEqmomPlanarMotion.hh
 * @brief Private access to the existing prepared planar geometry transaction.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarMotionAccess
{
    struct SIMPLEFLUID_SOLVERS_LOCAL Frame
    {
        std::uint64_t epoch = 0;
        std::vector<double> before, after, swept;
        MeshMotionDiagnostics diagnostics;
    };

    [[nodiscard]] static Frame capture(const EqmomPlanarMotion& motion)
    {
        return {motion.mesh_ptr()->geometry_epoch(), motion.d_old_cell_volumes, motion.d_new_cell_volumes,
            motion.d_face_mesh_fluxes, motion.d_diagnostics};
    }

    [[nodiscard]] static double accepted_surface(const EqmomPlanarMotion& motion)
    {
        return motion.d_accepted_surface_elevation;
    }

    static void begin(EqmomPlanarMotion& motion, double target, double duration)
    {
        motion.begin_trial_impl(target, duration, true, true);
    }

    static void stage_restart(EqmomPlanarMotion& motion, double surface)
    {
        // Use the prepared path for a composite as well, where the legacy
        // entry preserves its existing restart transaction semantics.
        if (motion.d_family == EqmomPlanarMotion::Family::CompositeAffine)
            motion.begin_trial_impl(surface, std::nullopt, true, true);
        else
            motion.stage_restart_geometry(surface, true);
    }

    static void rollback(EqmomPlanarMotion& motion, Frame& accepted)
    {
        if (motion.has_active_trial())
            motion.rollback_trial_preserving_epoch(accepted.epoch);
        motion.d_old_cell_volumes = std::move(accepted.before);
        motion.d_new_cell_volumes = std::move(accepted.after);
        motion.d_face_mesh_fluxes = std::move(accepted.swept);
        motion.d_diagnostics = accepted.diagnostics;
    }
};
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
