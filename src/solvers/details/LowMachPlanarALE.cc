/** @file LowMachPlanarALE.cc
 * @brief Prescribed planar mesh motion for native low-Mach flow.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "parallel/CollectiveAgreement.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachViscousMomentum.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using low_mach_detail::acceleration_components;
using low_mach_detail::acceleration_vector;
using low_mach_detail::check;
using low_mach_detail::LO;
} // namespace

LowMachMixtureSolver::PlanarMotionFrame LowMachMixtureSolver::capture_planar_motion_frame(
    const PlanarMotion& motion, bool forced) const
{
    PlanarMotionFrame frame{};
    frame.preserve = forced || std::holds_alternative<Mesh::MultiRegionPtr>(d->mesh->variant()) ||
                     d->preserves_planar_trial() || viscous_momentum_detail::enabled(d->options) ||
                     !d->options.eqmom_families.empty() || d->diagnostics.vented_surface.has_value() ||
                     (d->active_controller_motion && d->options.qbmm_families.empty());
    if (frame.preserve)
        collective_detail::collective_local_validation(*d->mesh, "Accepted planar motion history",
            [&]
            {
                frame.old_volumes = motion.d_old_cell_volumes;
                frame.new_volumes = motion.d_new_cell_volumes;
                frame.swept_rates = motion.d_face_mesh_fluxes;
                frame.diagnostics = motion.d_diagnostics;
            });
    return frame;
}

std::shared_ptr<LowMachMixtureSolver::ALEGeometryCertificate> LowMachMixtureSolver::capture_accepted_geometry(
    const PlanarMotion& motion) const
{
    const auto& mesh = *d->mesh;
    collective_detail::collective_local_validation(mesh, "Accepted planar geometry authority",
        [&]
        {
            qbmm_detail::validate_capability(d->options, mesh, true, acceleration_vector(d->active_body_acceleration));
            d->validate_planar_controller_authority(motion);
            check(d->initialized && d->epoch == mesh_geometry_epoch(mesh) && !motion.has_active_trial() &&
                      motion.mesh_ptr().get() == d->mesh.get() &&
                      (!d->accepted_planar_motion || d->accepted_planar_motion == motion.d_authority),
                "Planar authority must be live, idle and bound to this exact current accepted mesh.");
        });
    const auto snapshot = motion.snapshot(); // Collective exact native-axis/motion-lease proof, no EOS.
    std::shared_ptr<ALEGeometryCertificate> result;
    collective_detail::collective_local_validation(mesh, "Owned planar geometry certificate",
        [&]
        {
            result = std::make_shared<ALEGeometryCertificate>();
            result->owner = d->planar_owner;
            result->motion_identity = motion.d_authority;
            result->geometry_identity = mesh.geometry_identity();
            result->source = snapshot;
            result->logical_geometry = d->logical_geometry;
            result->old_geometry_epoch = result->new_geometry_epoch = d->epoch;
            result->old_volumes.resize(mesh.num_local_cells());
            result->new_volumes.resize(mesh.num_local_cells());
            result->swept_flux.assign(mesh.num_faces(), 0.);
            for (size_t c = 0; c < mesh.num_local_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                result->old_volumes[c] = result->new_volumes[c] = mesh.cell_volume(cell);
                result->cell_ids.push_back(mesh.cell_global_id(cell));
                result->cell_geometry_ids.push_back(mesh.cell_geometry_global_id(cell));
            }
            for (size_t f = 0; f < mesh.num_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                result->face_ids.push_back(mesh.face_global_id(face));
                result->face_geometry_ids.push_back(mesh.face_geometry_global_id(face));
            }
        });
    return result;
}

void LowMachMixtureSolver::restore_accepted_after_motion(
    PlanarMotion& motion, std::span<const double> absolute_flux, PlanarMotionFrame& accepted_frame)
{
    rollback_planar_geometry(motion, accepted_frame);
    if (d->initialized)
        d->publish_fields(d->accepted);
    for (size_t f = 0; f < absolute_flux.size(); ++f)
        d->flux.set_owned_value(static_cast<LO>(f), absolute_flux[f]);
    d->flux.sync_ghosts();
    // No logical accepted geometry, accepted state or trial_nonce change.
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_ale(double dt, PlanarMotion& motion, double target_surface,
    const std::vector<CellSources>& sources, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewPlanar);
    return preview_planar_impl(dt, motion, target_surface, sources, nullptr, controller).value();
}
LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_ale_with_sources(double dt, PlanarMotion& motion,
    double target_surface, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewPlanarWithSources);
    collective_detail::collective_local_validation(*d->mesh, "Planar source provider ownership",
        [&] { check(bool(provider), "Planar source preview requires an immutable provider."); });
    return preview_planar_impl(dt, motion, target_surface, {}, std::move(provider), controller).value();
}
LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_ale_with_qbmm_sources(double dt, PlanarMotion& motion,
    double target_surface, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewPlanarWithQbmmSources);
    collective_detail::collective_local_validation(*d->mesh, "Planar source provider ownership",
        [&] { check(bool(provider), "Planar source preview requires an immutable provider."); });
    return preview_planar_impl(dt, motion, target_surface, {}, std::move(provider), controller, true).value();
}
std::optional<LowMachMixtureSolver::Trial> LowMachMixtureSolver::preview_planar_impl(double dt, PlanarMotion& motion,
    double target_surface, const std::vector<CellSources>& sources, std::shared_ptr<const SourceStageProvider> provider,
    const ControllerLease* controller, bool coherent_qbmm, const vented_detail::Boundary* vented,
    vessel_thermal_detail::Transaction* vessel_thermal)
{
    require_controller(controller);
    const auto& mesh = *d->mesh;
    height_timing_detail::Timer geometry_timer(&LowMachHeightTiming::geometry_seconds);
    const auto force = d->active_body_acceleration ? acceleration_vector(d->active_body_acceleration)
                                                   : (provider ? provider->body_acceleration : std::nullopt);
    const bool linear = uses_qbmm_linear_transport(d->options.qbmm_model);
    const bool kinetic = uses_qbmm_kinetic_transport(d->options.qbmm_model);
    const bool explicit_family = linear || kinetic;
    const auto axis = static_cast<size_t>(motion.options().axis);
    if (vented)
        vented_detail::validate_boundary(mesh, d->options, *vented, axis, force);
    collective_detail::collective_local_validation(mesh, "Prescribed planar preview input",
        [&]
        {
            check(d->initialized && d->epoch == mesh_geometry_epoch(mesh) && motion.mesh_ptr().get() == d->mesh.get() &&
                      !motion.has_active_trial(),
                "Planar preview requires initialized accepted geometry and its explicit idle motion authority.");
            const bool has_qbmm = !d->options.qbmm_families.empty();
            qbmm_detail::validate_capability(d->options, mesh, true, force);
            check(!has_qbmm || !provider || coherent_qbmm,
                "Planar QBMM source providers require the coherent reacting controller.");
            check(!coherent_qbmm || (has_qbmm && controller && controller->reacting_source_authority && provider),
                "Planar QBMM source preview requires the reacting controller and an immutable source provider.");
            if (linear && force)
            {
                check(coherent_qbmm && d->active_qbmm_controller && force == provider->body_acceleration,
                    "Forced planar SSPRK2 requires its matching reacting source and motion controller.");
                d->validate_forced_linear_geometry();
            }
            check(std::isfinite(dt) && dt > 0 && std::isfinite(target_surface),
                "Planar preview needs a finite target and positive finite timestep.");
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (!mesh.is_geometry_exterior_face(face))
                    continue;
                // Cell-supplied phase drift is a wall contract. Kinetic node
                // velocities are interior constitutive values, with zero wall packets.
                const auto& drift = d->accepted.cells[mesh.owner_cell(face)].drift_velocity;
                for (size_t a = 0; a < drift.size(); ++a)
                    if (!(vented && vented->escape_eqmom && vented->cap(face) &&
                            eqmom_native_detail::bound(d->options, a)))
                        check(drift[a].dot(mesh.face_area_vector(face)) == 0.,
                            "Impermeable wall requires zero normal phase slip.");
            }
        });
    collective_detail::require_uniform_value(mesh, dt, "Prescribed planar timestep");
    collective_detail::require_uniform_value(mesh, target_surface, "Prescribed planar target");
    collective_detail::require_uniform_value(mesh, int(force.has_value()), "Prescribed planar acceleration presence");
    if (force)
        for (size_t axis = 0; axis < 3; ++axis)
            collective_detail::require_uniform_value(mesh, force->component(axis), "Prescribed planar acceleration");
    auto certificate = capture_accepted_geometry(motion);
    const bool sectional = !d->options.eqmom_families.empty();
    if (sectional)
        eqmom_native_detail::validate_geometry(mesh, true);
    const double accepted_surface = certificate->source.surface_elevation();
    viscous_momentum_detail::validate_planar(
        mesh, d->options, axis, accepted_surface, target_surface != accepted_surface, vented != nullptr);
    std::vector<double> accepted_flux;
    std::vector<qbmm_linear_detail::PlanarFaceGeometry> old_faces;
    std::vector<eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces;
    std::vector<Mesh::Vec3> old_cell_centers;
    collective_detail::collective_local_validation(mesh, "Planar accepted absolute flux receipt",
        [&]
        {
            accepted_flux.resize(mesh.num_owned_faces());
            for (size_t f = 0; f < accepted_flux.size(); ++f)
                accepted_flux[f] = d->flux.local_value(static_cast<LO>(f));
            if (explicit_family)
                old_faces = qbmm_linear_detail::capture_planar_face_geometry(mesh);
            if (sectional)
                eqmom_old_faces = eqmom_transport_detail::capture_eqmom_planar_faces(mesh);
            if (kinetic)
            {
                old_cell_centers.reserve(mesh.num_owned_cells());
                for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
                    old_cell_centers.push_back(mesh.cell_centroid(static_cast<LO>(c)));
            }
            certificate->target_surface = target_surface;
            certificate->time_step = dt;
        });
    auto accepted_frame = capture_planar_motion_frame(motion, force.has_value() || vented);
    if (accepted_frame.preserve)
    {
        // Keep the accepted metrics and gradient rows through this
        // synchronous preview. Commit and restart rebuild their geometry.
        accepted_frame.transport_geometry = d->momentum_driver.d_geometry.shared_geometry();
        accepted_frame.layout = mesh.topology().layout_generation();
        accepted_frame.composite_skew = d->composite_skew;
    }
    std::optional<Trial> result;
    try
    {
        motion.begin_trial_impl(target_surface, dt, accepted_frame.preserve);
        const auto ale = FVM::make_validated_planar_ale_control_volume_state(mesh, motion);
        collective_detail::collective_local_validation(mesh, "Planar accepted-old storage match",
            [&]
            {
                check(certificate->old_volumes.size() == ale.old_cell_volumes().size() &&
                          certificate->old_geometry_epoch == ale.old_geometry_epoch() &&
                          std::equal(certificate->old_volumes.begin(), certificate->old_volumes.end(),
                              ale.old_cell_volumes().begin()),
                    "Planar trial did not start from actual accepted-old CV storage.");
                certificate->new_volumes.assign(ale.new_cell_volumes().begin(), ale.new_cell_volumes().end());
                certificate->swept_flux.assign(ale.face_mesh_fluxes().begin(), ale.face_mesh_fluxes().end());
                certificate->new_geometry_epoch = ale.new_geometry_epoch();
            });
        d->refresh_numeric_geometry(accepted_frame.preserve);
        if (vented && std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant()))
            vented_detail::validate_boundary(mesh, d->options, *vented, axis, force);
        const qbmm_linear_detail::PlanarTransportGeometry geometry{ale, old_faces, old_cell_centers};
        if (sectional)
            eqmom_native_detail::validate_geometry(mesh, true);
        geometry_timer.stop();
        result = preview_impl(dt, sources, std::move(provider), controller, &ale, coherent_qbmm,
            explicit_family ? &geometry : nullptr, eqmom_old_faces, vented, vessel_thermal);
        if (result)
            result->ale_geometry = certificate;
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        restore_accepted_after_motion(motion, accepted_flux, accepted_frame);
        std::rethrow_exception(failure);
    }
    restore_accepted_after_motion(motion, accepted_flux, accepted_frame);
    return result;
}

std::optional<LowMachMixtureSolver::Trial> LowMachMixtureSolver::preview_vented(double dt, PlanarMotion& motion,
    double target_surface, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller,
    const vented_detail::Boundary& boundary, vessel_thermal_detail::Transaction* vessel_thermal)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewVented);
    collective_detail::collective_local_validation(*d->mesh, "Vented reacting authority",
        [&]
        {
            check(controller && controller->reacting_source_authority && provider,
                "Vented preview requires the reacting controller and immutable source provider.");
        });
    return preview_planar_impl(dt, motion, target_surface, {}, std::move(provider), controller,
        !d->options.qbmm_families.empty(), &boundary, vessel_thermal);
}

void LowMachMixtureSolver::commit_ale(const Trial& trial, PlanarMotion& motion, const ControllerLease* controller)
{
    commit_planar_impl(trial, motion, controller, nullptr);
}

void LowMachMixtureSolver::commit_planar_impl(const Trial& trial, PlanarMotion& motion,
    const ControllerLease* controller, const ControllerRestartDiagnostics* controller_diagnostics)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::CommitPlanar);
    require_controller(controller);
    const auto& mesh = *d->mesh;
    State candidate;
    Diagnostics statistics;
    std::vector<double> candidate_flux, accepted_flux;
    std::shared_ptr<const ALEGeometryCertificate> certificate;
    std::shared_ptr<const QbmmPublication> publication;
    std::shared_ptr<const turbulence_detail::Candidate> turbulence_candidate;
    collective_detail::collective_local_validation(mesh, "Explicit planar trial commit preflight",
        [&]
        {
            d->validate_planar_controller_authority(motion);
            certificate = trial.ale_geometry;
            check(certificate && certificate->owner == d->planar_owner &&
                      certificate->motion_identity == motion.d_authority &&
                      certificate->geometry_identity == mesh.geometry_identity() && trial.owner == this &&
                      trial.nonce == d->trial_nonce && trial.base_revision == d->accepted.revision &&
                      trial.logical_geometry == d->logical_geometry &&
                      certificate->logical_geometry == d->logical_geometry &&
                      d->logical_geometry != std::numeric_limits<std::uint64_t>::max() &&
                      d->epoch == mesh_geometry_epoch(mesh) && motion.mesh_ptr().get() == d->mesh.get() &&
                      (!d->accepted_planar_motion || d->accepted_planar_motion == motion.d_authority) &&
                      !motion.has_active_trial() && trial.preview_id != 0 &&
                      trial.face_flux.size() == mesh.num_owned_faces(),
                "Moving trial requires its exact explicit live motion and unconsumed logical accepted authority.");
            if (d->turbulence)
            {
                check(bool(trial.turbulence_candidate), "Moving trial lacks its retained turbulence candidate.");
                turbulence_candidate = trial.turbulence_candidate;
            }
            qbmm_detail::validate_state(d->options, trial.candidate);
            if (trial.statistics.vented_surface)
                check(vented_detail::satisfies_flow_gates(d->options, trial.statistics),
                    "An unconverged vented height candidate cannot be committed.");
            candidate = trial.candidate;
            statistics = trial.statistics;
            candidate_flux = trial.face_flux;
            publication = prepare_qbmm_publication(trial, controller_diagnostics);
            accepted_flux.resize(mesh.num_owned_faces());
            for (size_t f = 0; f < accepted_flux.size(); ++f)
                accepted_flux[f] = d->flux.local_value(static_cast<LO>(f));
        });
    collective_detail::require_uniform_value(mesh, trial.preview_id, "Planar collective trial selection");
    auto accepted_frame = capture_planar_motion_frame(
        motion, statistics.body_acceleration_m_per_s2.has_value() || statistics.vented_surface.has_value());
    try
    {
        motion.begin_trial_impl(certificate->target_surface, certificate->time_step, accepted_frame.preserve);
        const auto ale = FVM::make_validated_planar_ale_control_volume_state(mesh, motion);
        collective_detail::collective_local_validation(mesh, "Exact retained planar geometry restaging",
            [&]
            {
                const auto same = [](const auto& saved, auto actual)
                { return saved.size() == actual.size() && std::equal(saved.begin(), saved.end(), actual.begin()); };
                check(same(certificate->old_volumes, ale.old_cell_volumes()) &&
                          same(certificate->new_volumes, ale.new_cell_volumes()) &&
                          same(certificate->swept_flux, ale.face_mesh_fluxes()),
                    "Re-staged CV/swept receipt differs from the retained immutable geometry certificate.");
                certificate->validate_maps(mesh);
            });
        d->refresh_numeric_geometry();
        d->stage_publication_fields(candidate, candidate_flux);
        if (d->turbulence)
            turbulence_candidate = d->turbulence->stage_candidate(d->options, *turbulence_candidate, statistics);
        motion.accept_trial();
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        restore_accepted_after_motion(motion, accepted_flux, accepted_frame);
        std::rethrow_exception(failure);
    }
    d->publish_staged_fields();
    if (d->turbulence)
        d->turbulence->publish_staged_candidate(std::move(turbulence_candidate));
    d->accepted = std::move(candidate);
    d->diagnostics = std::move(statistics);
    if (!d->options.eqmom_families.empty() || d->diagnostics.vented_surface)
        d->accepted_planar_motion = motion.d_authority;
    if (publication)
    {
        d->qbmm_publication = std::move(publication);
        d->accepted_qbmm_controller = d->active_qbmm_controller;
        d->accepted_planar_motion = motion.d_authority;
        d->explicit_family_force_recorded = d->preserves_planar_trial();
        d->needs_restart_controller = false;
    }
    if (d->options.qbmm_families.empty())
    {
        d->accepted_count_only_body_acceleration = acceleration_components(d->diagnostics.body_acceleration_m_per_s2);
        d->count_only_force_provenance_recorded = true;
    }
    ++d->logical_geometry;
    ++d->trial_nonce;
}

LowMachMixtureSolver::Checkpoint LowMachMixtureSolver::checkpoint(const PlanarMotion& motion) const
{
    auto geometry = capture_accepted_geometry(motion);
    Checkpoint result;
    collective_detail::collective_local_validation(*d->mesh, "Planar checkpoint state ownership",
        [&]
        {
            d->validate_planar_checkpoint_provenance(motion);
            // Preserve the accepted interval as well as the geometry at its end. The
            // boundary flux can carry a nonzero sweep even though the motion is idle.
            if (std::holds_alternative<Mesh::MultiRegionPtr>(d->mesh->variant()) || d->requires_coupled_restart())
            {
                geometry->old_volumes = motion.d_old_cell_volumes;
                geometry->swept_flux = motion.d_face_mesh_fluxes;
                geometry->checkpoint_diagnostics = motion.d_diagnostics;
            }
            result = checkpoint_state();
        });
    result.ale_geometry = std::move(geometry);
    return result;
}

void LowMachMixtureSolver::rollback_planar_geometry(PlanarMotion& motion, PlanarMotionFrame& accepted_frame)
{
    const bool active = motion.has_active_trial();
    const bool preserve = accepted_frame.preserve;
    if (active)
    {
        if (preserve)
            motion.rollback_trial_preserving_epoch();
        else
            motion.rollback_trial();
    }
    if (preserve)
    {
        motion.d_old_cell_volumes = std::move(accepted_frame.old_volumes);
        motion.d_new_cell_volumes = std::move(accepted_frame.new_volumes);
        motion.d_face_mesh_fluxes = std::move(accepted_frame.swept_rates);
        motion.d_diagnostics = accepted_frame.diagnostics;
    }
    // A failed refresh can leave some trial caches rebuilt before it updates d->epoch.
    const auto& mesh = *d->mesh;
    const auto& saved = accepted_frame.transport_geometry;
    // Prepare a local copy without publishing it. All ranks agree on
    // failures and whether either cache must be rebuilt in the same vote.
    auto transport = d->momentum_driver.d_geometry;
    std::array<int, 3> local{}, global{};
    const auto error = SimpleFluid::detail::capture_local_failure(
        [&]
        {
            const auto epoch = mesh_geometry_epoch(mesh);
            local[0] = active || d->epoch != epoch || d->trial_pressure.has_value();
            local[1] = !saved || !d->pressure || saved->mesh != &mesh || saved->epoch != epoch ||
                       saved->identity != mesh.geometry_identity() ||
                       accepted_frame.layout != mesh.topology().layout_generation();
            if (!local[1])
            {
                d->pressure->gradient_cache().require_mesh(mesh);
                transport.refresh(saved);
            }
        });
    local[2] = bool(error);
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, int(local.size()), local.data(), global.data());
    if (global[2])
        SimpleFluid::detail::throw_collective_failure(
            error, [] { return std::runtime_error("Planar rollback geometry failed on another rank."); });
    if (!global[0])
        return;
    if (global[1])
    {
        d->refresh_numeric_geometry();
        return;
    }
    d->trial_pressure.reset();
    d->momentum_driver.d_geometry = std::move(transport);
    d->momentum_driver.d_solver.notify_operator_values_changed();
    d->pressure_driver.invalidate_numeric_setup();
    d->composite_skew = accepted_frame.composite_skew;
    d->epoch = saved->epoch;
}

void LowMachMixtureSolver::restore(const Checkpoint& saved, PlanarMotion& motion, const ControllerLease* controller)
{
    require_controller(controller);
    const auto& mesh = *d->mesh;
    PlanarMotionFrame restored_frame{};
    auto accepted_controller = saved.qbmm_controller_signature;
    if (d->options.qbmm_model.capillarity && saved.diagnostics.correctors > 0 &&
        (!saved.qbmm_publication || !saved.qbmm_publication->controller_diagnostics))
        accepted_controller.reset();
    State candidate;
    Diagnostics statistics;
    std::shared_ptr<const QbmmPublication> publication;
    std::shared_ptr<const turbulence_detail::Candidate> turbulence_candidate;
    collective_detail::collective_local_validation(mesh, "Planar checkpoint authority",
        [&]
        {
            d->validate_planar_controller_authority(motion);
            const auto active_force = acceleration_vector(d->active_body_acceleration);
            const auto force =
                saved.explicit_family_force_recorded ? saved.diagnostics.body_acceleration_m_per_s2 : active_force;
            qbmm_detail::validate_capability(d->options, mesh, true, force);
            check(!d->controller_active || force == active_force,
                "Planar checkpoint belongs to a different acceleration configuration.");
            check(saved.owner == this && saved.ale_geometry && saved.ale_geometry->owner == d->planar_owner &&
                      saved.ale_geometry->motion_identity == motion.d_authority &&
                      saved.ale_geometry->geometry_identity == mesh.geometry_identity() &&
                      saved.ale_geometry->logical_geometry == saved.logical_geometry &&
                      (!d->accepted_planar_motion || d->accepted_planar_motion == motion.d_authority) &&
                      motion.mesh_ptr().get() == d->mesh.get() && !motion.has_active_trial() && d->initialized &&
                      d->epoch == mesh_geometry_epoch(mesh) &&
                      d->logical_geometry != std::numeric_limits<std::uint64_t>::max() &&
                      saved.state.cells.size() == mesh.num_owned_cells() &&
                      saved.face_flux.size() == mesh.num_owned_faces(),
                "Planar checkpoint requires its exact explicit live motion and unchanged native topology.");
            check(!d->controller_active || d->active_qbmm_controller == saved.qbmm_controller_signature,
                "Planar QBMM checkpoint belongs to a different coupled source configuration.");
            check(!saved.qbmm_legacy_default_only || !d->controller_active || d->active_legacy_compatible,
                "Legacy QBMM checkpoint requires default force and constitutive-law configuration.");
            qbmm_detail::validate_state(d->options, saved.state);
            const auto& geometry = *saved.ale_geometry;
            geometry.validate_maps(mesh);
            if (geometry.checkpoint_diagnostics)
                restored_frame = {true, geometry.old_volumes, geometry.new_volumes, geometry.swept_flux,
                    *geometry.checkpoint_diagnostics};
            if (d->turbulence)
            {
                check(bool(saved.turbulence_candidate), "Planar checkpoint lacks saved turbulence state.");
                turbulence_candidate = saved.turbulence_candidate;
            }
            candidate = saved.state;
            statistics = saved.diagnostics;
            if (!d->options.qbmm_families.empty() || saved.qbmm_publication)
            {
                auto metadata = saved.qbmm_publication ? std::make_shared<QbmmPublication>(*saved.qbmm_publication)
                                                       : std::make_shared<QbmmPublication>();
                metadata->origin = QbmmStateOrigin::Checkpoint;
                publication = std::move(metadata);
            }
        });
    collective_detail::require_uniform_value(mesh, saved.generation, "Planar checkpoint generation");
    collective_detail::require_uniform_value(mesh, saved.logical_geometry, "Planar checkpoint logical geometry");
    collective_detail::require_uniform_value(mesh, candidate.thermodynamic_pressure, "Planar checkpoint pressure");
    collective_detail::require_uniform_value(mesh, candidate.time, "Planar checkpoint time");
    collective_detail::require_uniform_value(mesh, candidate.revision, "Planar checkpoint revision");
    collective_detail::require_uniform_value(
        mesh, int(saved.qbmm_controller_signature.has_value()), "Planar checkpoint controller presence");
    collective_detail::require_uniform_value(
        mesh, saved.qbmm_controller_signature.value_or(0), "Planar checkpoint controller signature");
    collective_detail::require_uniform_value(
        mesh, int(saved.qbmm_legacy_default_only), "Planar checkpoint legacy configuration restriction");
    auto accepted_frame = capture_planar_motion_frame(motion, statistics.body_acceleration_m_per_s2.has_value());
    try
    {
        motion.stage_restart_geometry(saved.ale_geometry->source.surface_elevation(), accepted_frame.preserve);
        collective_detail::collective_local_validation(mesh, "Planar checkpoint storage geometry",
            [&]
            {
                const auto& volumes = saved.ale_geometry->new_volumes;
                const auto live = motion.new_cell_volumes();
                check(volumes.size() == live.size() && std::equal(volumes.begin(), volumes.end(), live.begin()),
                    "Restored planar checkpoint volumes differ from the saved geometry.");
            });
        d->refresh_numeric_geometry();
        d->stage_publication_fields(candidate, saved.face_flux);
        if (d->turbulence)
            turbulence_candidate = d->turbulence->stage_candidate(d->options, *turbulence_candidate, statistics);
        motion.accept_trial();
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        rollback_planar_geometry(motion, accepted_frame);
        std::rethrow_exception(failure);
    }
    if (restored_frame.preserve)
        apply_coupled_planar_frame(motion, restored_frame, d->epoch);
    d->publish_staged_fields();
    if (d->turbulence)
        d->turbulence->publish_staged_candidate(std::move(turbulence_candidate));
    d->accepted = std::move(candidate);
    d->diagnostics = std::move(statistics);
    d->qbmm_publication = std::move(publication);
    d->accepted_qbmm_controller = accepted_controller;
    d->accepted_count_only_body_acceleration = saved.count_only_body_acceleration;
    d->count_only_force_provenance_recorded = d->options.qbmm_families.empty();
    d->needs_restart_controller = accepted_controller.has_value();
    d->qbmm_legacy_default_only = saved.qbmm_legacy_default_only;
    d->explicit_family_force_recorded = saved.explicit_family_force_recorded;
    if (!d->options.qbmm_families.empty() || !d->options.eqmom_families.empty() || d->qbmm_publication)
        d->accepted_planar_motion = motion.d_authority;
    ++d->logical_geometry;
    ++d->trial_nonce;
}
} // namespace SimpleFluid::Reacting
