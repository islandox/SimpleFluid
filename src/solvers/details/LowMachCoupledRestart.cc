/** @file LowMachCoupledRestart.cc
 * @brief Transactional staging and publication of a preflighted v14 solver shard.
 */
#include "solvers/details/LowMachCoupledRestart.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <utility>
#include <variant>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using coupled_restart_io::geometry_fingerprint;
using coupled_restart_io::require;
using low_mach_detail::LO;

} // namespace

void Access::apply_prepared_restore(LowMachMixtureSolver& solver, LowMachMixtureSolver::PlanarMotion* motion,
    const LowMachMixtureSolver::ControllerLease* controller, PreparedRestore&& prepared,
    const std::function<void()>& on_staged_before_publish)
{
    solver.require_controller(controller);
    auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const auto generation = std::max(d.trial_nonce, prepared.saved_trial_nonce) + 1;
    const auto stage_fields_and_participant = [&]
    {
        d.stage_publication_fields(prepared.state, prepared.face_flux);
        if (d.turbulence)
            prepared.turbulence_candidate = d.turbulence->stage_candidate(
                d.options, *prepared.turbulence_candidate, prepared.diagnostics, &prepared.state);
        if (prepared.diagnostics.vessel_thermal)
            prepared.diagnostics.vessel_thermal->geometry_epoch = mesh_geometry_epoch(mesh);
        if (on_staged_before_publish)
            on_staged_before_publish();
    };

    const auto publish_accepted_fields = [&]
    {
        d.publish_staged_fields();
        if (d.turbulence)
            d.turbulence->publish_staged_candidate(std::move(prepared.turbulence_candidate));
        d.accepted = std::move(prepared.state);
        d.diagnostics = std::move(prepared.diagnostics);
        d.qbmm_publication = std::move(prepared.publication);
        d.accepted_qbmm_controller = prepared.accepted_qbmm_controller;
        d.accepted_count_only_body_acceleration = prepared.count_only_body_acceleration;
        d.count_only_force_provenance_recorded = prepared.count_only_force_provenance_recorded;
        d.explicit_family_force_recorded = prepared.explicit_family_force_recorded;
        d.qbmm_legacy_default_only = prepared.qbmm_legacy_default_only;
        d.needs_restart_controller = false;
        d.initialized = true;
        d.trial_nonce = generation;
    };

    if (motion)
    {
        auto accepted_frame = solver.capture_planar_motion_frame(*motion, true);
        const bool replay = std::holds_alternative<LowMachMixtureSolver::Mesh::MultiRegionPtr>(mesh.variant()) &&
                            prepared.motion_diagnostics.time_step > 0.;
        const bool stage_geom = motion->snapshot().surface_elevation() != prepared.surface_elevation || replay;
        try
        {
            if (stage_geom)
                LowMachMixtureSolver::stage_coupled_planar_restart(
                    *motion, prepared.motion_diagnostics, accepted_frame.preserve);
            collective_detail::collective_local_validation(mesh, "Coupled v14 planar restored geometry",
                [&]
                {
                    const auto execution = acquire_mesh_execution(mesh);
                    require(geometry_fingerprint(mesh, true) == prepared.archived_geometry,
                        "Coupled v14 restored planar geometry differs from archived frame.");
                    for (std::size_t c = 0; c < prepared.motion_new_volumes.size(); ++c)
                        require(prepared.motion_new_volumes[c] == mesh.cell_volume(static_cast<LO>(c)),
                            "Coupled v14 planar new volumes differ from the staged geometry.");
                    if (replay)
                    {
                        // A divergence-free change to the interior sweeps can pass cellwise GCL.
                        // Require exact agreement with the represented affine interval as well.
                        require(std::ranges::equal(motion->old_cell_volumes(), prepared.motion_old_volumes),
                            "Coupled v14 composite old volume differs from the archived affine interval.");
                        require(std::ranges::equal(motion->face_mesh_fluxes(), prepared.motion_swept_rates),
                            "Coupled v14 composite face sweep differs from the archived affine interval.");
                        const auto& actual = motion->diagnostics();
                        const auto& saved = prepared.motion_diagnostics;
                        require(actual.maximum_absolute_gcl_residual == saved.maximum_absolute_gcl_residual &&
                                    actual.maximum_normalized_gcl_residual == saved.maximum_normalized_gcl_residual,
                            "Coupled v14 composite GCL diagnostics differ from the archived affine interval.");
                    }
                });
            if (stage_geom)
                d.refresh_numeric_geometry();
            // Stage the participant while the planar trial can still roll back.
            stage_fields_and_participant();
            if (stage_geom)
                motion->accept_trial();
        }
        catch (...)
        {
            const auto failure = std::current_exception();
            solver.rollback_planar_geometry(*motion, accepted_frame);
            std::rethrow_exception(failure);
        }
        const auto live_epoch = mesh_geometry_epoch(mesh);
        LowMachMixtureSolver::PlanarMotionFrame frame{true, std::move(prepared.motion_old_volumes),
            std::move(prepared.motion_new_volumes), std::move(prepared.motion_swept_rates),
            prepared.motion_diagnostics};
        LowMachMixtureSolver::apply_coupled_planar_frame(*motion, frame, live_epoch);
        publish_accepted_fields();
        if (!d.options.qbmm_families.empty() || !d.options.eqmom_families.empty() || d.qbmm_publication)
            d.accepted_planar_motion = LowMachMixtureSolver::planar_motion_authority(*motion);
        ++d.logical_geometry;
    }
    else
    {
        collective_detail::collective_local_validation(mesh, "Coupled v14 fixed geometry verification",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                require(geometry_fingerprint(mesh, false) == prepared.archived_geometry,
                    "Coupled v14 fixed mesh geometry differs from archived frame.");
            });
        stage_fields_and_participant();
        publish_accepted_fields();
    }
}
} // namespace SimpleFluid::Reacting::coupled_restart_detail

namespace SimpleFluid::Reacting
{
void LowMachMixtureSolver::stage_coupled_planar_restart(
    PlanarMotion& motion, const MeshMotionDiagnostics& diagnostics, bool preserve)
{
    std::optional<PlanarMotion::CompositeInterval> interval;
    if (std::holds_alternative<Mesh::MultiRegionPtr>(motion.mesh_ptr()->variant()) && diagnostics.time_step > 0.)
        interval.emplace(diagnostics.old_surface_elevation, diagnostics.time_step);
    motion.stage_restart_geometry(diagnostics.new_surface_elevation, preserve, interval);
}

void LowMachMixtureSolver::apply_coupled_planar_frame(
    PlanarMotion& motion, PlanarMotionFrame& frame, std::uint64_t live_epoch)
{
    motion.d_old_cell_volumes = std::move(frame.old_volumes);
    motion.d_new_cell_volumes = std::move(frame.new_volumes);
    motion.d_face_mesh_fluxes = std::move(frame.swept_rates);
    motion.d_diagnostics = frame.diagnostics;
    if (motion.d_diagnostics.time_step == 0)
        motion.d_diagnostics.old_geometry_epoch = live_epoch;
    motion.d_diagnostics.new_geometry_epoch = live_epoch;
    motion.d_diagnostics.trial_active = false;
}

LowMachMixtureSolver::PlanarMotion::Authority LowMachMixtureSolver::planar_motion_authority(
    const PlanarMotion& motion) noexcept
{
    return motion.d_authority;
}
} // namespace SimpleFluid::Reacting
