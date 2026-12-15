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
#include <utility>
#include <variant>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using coupled_restart_io::geometry_fingerprint;
using coupled_restart_io::require;
using low_mach_detail::LO;

// A divergence-free change to interior swept rates passes a cellwise GCL
// check. Reconstruct the predecessor independently on the frozen providers
// and require the actual signed affine sweep for every visible face.
void validate_composite_interval(const LowMachMixtureSolver::Mesh& mesh,
    const LowMachMixtureSolver::PlanarMotion& motion, const Access::PreparedRestore& frame)
{
    const auto* composite = std::get_if<LowMachMixtureSolver::Mesh::MultiRegionPtr>(&mesh.variant());
    const double dt = frame.motion_diagnostics.time_step;
    if (!composite || dt == 0.)
        return;
    const auto& ref = motion.reference_geometry_edges()[2];
    const double previous_top = ref.back() + (frame.motion_diagnostics.old_surface_elevation - ref.back());
    const auto previous = Meshes::PlanarALEGeometryAccess::clone_unleased(**composite, {ref.front(), previous_top});
    const auto lease = previous->acquire_execution_view();
    for (std::size_t c = 0; c < frame.motion_old_volumes.size(); ++c)
    {
        const auto id = mesh.cell_geometry_global_id(static_cast<LO>(c));
        require(previous->cell_volume(id) == frame.motion_old_volumes[c],
            "Coupled v14 composite old volume differs from the archived affine interval.");
    }
    for (std::size_t f = 0; f < frame.motion_swept_rates.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const auto id = mesh.face_geometry_global_id(face);
        const auto displacement = mesh.face_centroid(face) - previous->face_centroid(id);
        require(displacement.dot(mesh.face_area_vector(face)) / dt == frame.motion_swept_rates[f],
            "Coupled v14 composite face sweep differs from the archived affine interval.");
    }
}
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
        const bool stage_geom = motion->snapshot().surface_elevation() != prepared.surface_elevation;
        try
        {
            if (stage_geom)
                LowMachMixtureSolver::stage_coupled_planar_restart(
                    *motion, prepared.surface_elevation, accepted_frame.preserve);
            collective_detail::collective_local_validation(mesh, "Coupled v14 planar restored geometry",
                [&]
                {
                    const auto execution = acquire_mesh_execution(mesh);
                    require(geometry_fingerprint(mesh, true) == prepared.archived_geometry,
                        "Coupled v14 restored planar geometry differs from archived frame.");
                    for (std::size_t c = 0; c < prepared.motion_new_volumes.size(); ++c)
                        require(prepared.motion_new_volumes[c] == mesh.cell_volume(static_cast<LO>(c)),
                            "Coupled v14 planar new volumes differ from the staged geometry.");
                    validate_composite_interval(mesh, *motion, prepared);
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
void LowMachMixtureSolver::stage_coupled_planar_restart(PlanarMotion& motion, double surface_elevation, bool preserve)
{
    motion.stage_restart_geometry(surface_elevation, preserve);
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
